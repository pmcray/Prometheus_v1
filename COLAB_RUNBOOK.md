# Prometheus v1 (`v0.12.0`) — Colab GPU Execution Runbook

Everything below is ready to execute on Google Colab GPU (**L4 / A100 / G4** recommended for unquantized BF16; **T4** supported via 4-bit bitsandbytes). No `sudo` or live workstation changes were made overnight — review Step 1 before applying any optional `deploy/` updates.

---

## 0. Workstation Pre-Flight Check (10 seconds, read-only)

```bash
cd /home/pmc/Prometheus_v1
. .venv/bin/activate
prometheus-preflight
```

Expected: all 7 checks `[PASS]` (`Result: READY`), confirming `v0.12.0` package/notebook/wheel parity, Lean `4.34.1` + Lean `4.9.0` compilation & `lakefile.lean` typecheck, pinned `model_pins`, and `deploy/rclone-sync.sh` telemetry coverage.

### End-to-End Cryptographic Audit Verification (`v0.7.0`, read-only)
```bash
sudo /home/pmc/Prometheus_v1/.venv/bin/prometheus-governor verify \
    --exchange /var/lib/prometheus-governor/drive/run-001 \
    --home /var/lib/prometheus-governor/home \
    --require-pubkey
```
*(Once `/var/lib/prometheus-governor/venv` is upgraded to `v0.7.0+`, you can also invoke `sudo -u governor /var/lib/prometheus-governor/venv/bin/prometheus-governor verify ...` directly.)*

---

## 1. Upload `v0.12.0` Wheel & Updated Notebook to Google Drive

Upload these files to `gdrive:prometheus/` (MyDrive → `prometheus/`):
1. `dist/prometheus_v1-0.12.0-py3-none-any.whl` (and rebuilt `hegemon-*.whl` with the `ae2c94d` I-1 fix)
2. **Recommended (zero-edit streamlined testbed):** Open `colab/prometheus_streamlined.ipynb` in Google Colab (7 cells, Colab Form dropdowns/checkboxes for `RUN_ID`, `MODEL_NAME`, `MODEL_PINS`, Gate G1 4-domain live LLM scorecard + ARC-AGI-3 OOD, resumable ARC-AGI-1 GPU synthesis, Hegemon I-1 check + 6-track gauntlet, and cryptographic audit integrity — no code editing needed).
3. **Full legacy Phases 0–4 notebook:** `colab/prometheus_runtime.ipynb` (46 cells; Cell 2 uses semantic version sorting so the latest wheel is automatically selected over earlier wheels).

### Generate a Unified or Comparative Markdown/HTML Report Locally
```bash
prometheus-report \
    --exchange /var/lib/prometheus-governor/drive/run-001 \
    --governor-home /var/lib/prometheus-governor/home \
    --out-md run-001-report.md \
    --out-html run-001-report.html

# Side-by-side comparison once run-002 exists:
prometheus-report \
    --exchange /var/lib/prometheus-governor/drive/run-001 \
    --compare /var/lib/prometheus-governor/drive/run-002 \
    --out-md run-001-vs-002.md
```

### Optional workstation `deploy/` updates (review before running `sudo`)
- `deploy/rclone-sync.sh` was updated in-repo to copy parent-level `prover_*.json` / `bakeoff_*.json` and per-run Phase 3/4/v0.9/v0.10 telemetry (`formalizer_report.json`, `scorecard.json`, `tier3_benchmark.json`, `multigen_replay.json`, `hegemon_multigen_checkpoint.json`, `hegemon_gauntlet.json`, `vs_transformer_scorecard.json`, `arc_benchmark.json`, `arc_official_eval.json`, `arc_governed_campaign.json`, `translation_benchmark.json`, `mundaneum_report.json`, `prover_*.json`) plus `hegemon_run_spec.json` so Observatory sees live telemetry without touching approvals or heartbeats.
- Review diff before installing (or preview a full offline wheel + `rclone-sync.sh` upgrade with `deploy/upgrade-governor.sh`):
  ```bash
  sudo diff -u /var/lib/prometheus-governor/rclone-sync.sh deploy/rclone-sync.sh
  sudo bash deploy/upgrade-governor.sh            # dry-run preview (makes no changes)
  sudo bash deploy/upgrade-governor.sh --apply    # offline wheel install + backup + verify
  ```
- Confirm workstation services are healthy:
  ```bash
  systemctl status prometheus-governor.service rclone-sync.timer
  ```
- Launch local read-only Observatory dashboard:
  ```bash
  prometheus-observatory serve \
      --exchange /var/lib/prometheus-governor/drive/run-001 \
      --governor-home /var/lib/prometheus-governor/home
  ```
  Open `http://127.0.0.1:8765/` (or `http://127.0.0.1:8765/?run=run-002` once `run-002` is bootstrapped).

---

## 2. Colab GPU Test Sequence (`run-001` — Phases 3 & 4)

### Step A — Session Bootstrap (Cells 1 → 2 → 3)
1. **Cell 1**: keep `RUN_ID = "run-001"`, `AUDIT_SEEDS = list(range(1000, 1050))`, `MODEL_PINS = {}`.
2. **Cell 2**: mounts Drive, installs `prometheus_v1-0.12.0-py3-none-any.whl`, initializes persistent `Gate` (`INSTALL_ROOT = "/content/installed_harness"`).
3. **Cell 3**: verifies fresh signed workstation heartbeat (`Heartbeat OK`).

### Step B — Phase 3 Law-Shift Stress Benchmark (**Cell 4f**, ~1–2 min on CPU)
- Run **Cell 4f** (`LAW_SHIFT_SEEDS = 400..411`).
- Expected:
  - Static Gen-0 post-shift accuracy drops (~50–60%) and triggers Ashby `HIGH_SURPRISE`.
  - Ashby `forgetting_adapt` (`gamma <= 0.65`) recovers to **~95–100%** post-shift accuracy.
  - Check **Observatory → Phase 3 Law-Shift Card** after next rclone tick (~60s).

### Step C — Goedel-Prover-V2-8B + Lean 4.9.0 + Mathlib v4.9.0 Prover Bake-off (**Cells 4b-setup → 4d-setup → 4d-run**)
1. **Cell 4b-setup**:
   - Change `MODEL_NAME = "goedel-prover-v2-8b"` (top of cell) and run.
   - Auto-selects BF16 (`--max-model-len 12288`) on L4/A100/G4, or 4-bit bitsandbytes (`--max-model-len 8192`) on T4.
   - Wait for `vLLM READY : ['Goedel-LM/Goedel-Prover-V2-8B']` and note the printed `HF commit SHA` (save this to pin `prover=goedel-prover-v2-8b@<40-hex>` later!).
2. **Cell 4d-setup** (~60–90s on first run):
   - Installs `elan` + `leanprover/lean4:v4.9.0`.
   - Calls `setup_prover_project("/content/PrometheusProver49", install_mathlib=True)` onto Colab's fast local ext4 disk (fetches prebuilt Mathlib v4.9.0 `.olean` cache).
   - Expected output:
     - `Stdlib check  : OK`
     - `Mathlib v4.9  : READY (import Mathlib verified!)` *(falls back cleanly to stdlib if cache download is unavailable)*.
3. **Cell 4d-run**:
   - Runs `ProverBakeoffRunner` with:
     - `PROVER_MODE = "per_theorem"` (proves each law theorem individually with Goedel-Prover-V2's native proof-plan prompt, then assembles & re-verifies the whole world file!)
     - `PROVER_ATTEMPTS = 2` (`pass@2`), `PROVER_REPAIRS = 2` (Lean 4 compiler-error self-correction rounds), `PROVER_USE_MATHLIB = MATHLIB_READY`.
   - Checkpoints atomically after EVERY world to `gdrive:prometheus/prover_goedel-prover-v2-8b.json` AND mirrors to `EXCHANGE_DIR/prover_goedel-prover-v2-8b.json` for Observatory.
   - Safe to interrupt/restart Colab at any point: re-running Cells 1 → 2 → 4b-setup → 4d-setup → 4d-run resumes from the last completed seed.

### Step D — Phase 4 Closed-Loop Lean 4 Formalizer (**Cell 4i**, optional ~1–2 min)
- Keep `USE_LLM_PROVER = False` first to verify fast constructive Lean `4.9` certificates from blanket observations (`formalizer_report.json` + hash-chained `formal_proof` events in Observatory).
- Optionally set `USE_LLM_PROVER = True` while `goedel-prover-v2-8b` is still running in vLLM to test live LLM-proved blanket certificates with `repair_rounds=2`!

### Step E — Phase 4 Code-Mutating Ashby Demo (**Cell 4h** → **Cell 6**, optional)
- Run **Cell 4h** to screen 3-stage validated sandboxed Python strategy tools (`harness/tools/strategy.py`, including `v0.7.0` `burst_resilient_scheduler` & `large_carrier_hunter`) & evaluators (`harness/evaluators/score.py`), publish `g4-tool` to Drive, then run **Cell 6** (`VARIANT_TO_INSTALL = "g4-tool"`) to observe live workstation Governor approval & atomic install.

### Step F — `v0.7.0` / `v0.8.0` Tier-2 & Tier-3 Stress Scorecards & Audit Integrity (**Cells 4j & 4k**, optional ~2–3 min)
- Run **Cell 4j** to save `scorecard.json` (Tier-2 bursty-noise, large-carrier, double-shift, and noise-hardened Active Verification results) for Observatory and run `verify_run_integrity()` directly on the Drive exchange.
- Run **Cell 4k** to run the `v0.8.0` Hidden-Law Lab v1 preview (`Tier3World`, 14 algebraic laws) with `FactoredBayesianBackend`, compare against `ExactBayesianBackend`, inspect WP2 structural lemma hints, and save `tier3_benchmark.json` for Observatory.

### Step G — `v0.12.0` Multi-Domain, Hegemon Gauntlet & Resumable Official ARC-AGI-1 Parallel GPU Synthesis (**Cells 4l–4o**)
- **Cell 4l**: Live continuous Hegemon campaign & held-out variant transfer benchmark (vLLM + Governor; bootstrap via `deploy/init-hegemon-run.sh --campaign`).
- **Cell 4m**: 4-domain Prometheus (5-Pillar + Beer VSM S1–S5) vs. pure autoregressive scorecard (`vs_transformer_scorecard.json`).
- **Cell 4n**: Clean-Corpus Mundaneum knowledge engine (`1914` Harris vs. `2027` Wikimedia paradigm-shift detection, `mundaneum_report.json`).
- **Cell 4o**: `v0.12.0` Hegemon 6-track long-horizon gauntlet (`hegemon_gauntlet.json`, auto-installing Hegemon wheel) + Resumable Official ARC-AGI-1 Friston-Gated Macro Wake-Sleep / DSL v3 & strictly-additive parallel vLLM GPU Python synthesizer (`arc_official_eval.json` + atomic `arc_official_eval.resume_state.json` every 10 tasks, `ARC_LLM_ON_TRAIN=False` building identical DSL motifs + macros on CPU in ~1 min so 100% of GPU time targets the 400 blind eval tasks, `ARC_LLM_PARALLEL=True` for ~3× faster concurrent candidate batching, curated sandbox grid helpers, `ARC_LLM_MAX_TOKENS=3072`, and `ARC_LLM_ENABLE_THINKING=True` auto-gated on `max_model_len >= 6144`). Start vLLM via **Cell 4b-setup** first to attach the live `ModelClient`.
- **Cell 4p (Gate G1 Live Open-Weight LLM Scorecard)**: Evaluates the live local vLLM model (`Qwen3-8B` and a `27B–32B` model, zero web APIs) against Prometheus (`learn=False`) across all 4 real domains (`Hidden-Law Lab` equal-budget interactive probes, `ARC-AGI-3` OOD unknown-rule games, `Hegemon` via full `hegemon.llm.LLMAgent`, and `Structural Translation`), excluding the synthetic DSL ARC self-test (`include_synthetic_arc=False`), with 95% bootstrap CIs, paired p-values, and full token + GPU-second compute accounting (`g1_live_llm_scorecard_<model>.{json,md}`).

---

## 3. Pinned Multi-Generation Self-Improvement (`run-002` — Cell 4g)

1. **On the workstation** (review `deploy/init-run-002.sh` carefully before running with `sudo`):
   - Note: update `deploy/init-run-002.sh` or set `MODEL_PIN="cortex=qwen3-8b@b968826d9c46dd6066d109eabc6255188de91218"` (and optionally add the `prover` pin once captured from Step C!).
   - Bootstrap `run-002` (creates separate `/var/lib/prometheus-governor/home-run-002` & `/var/lib/prometheus-governor/drive/run-002` without touching `run-001`), sync once, and point a governor/rclone instance at `run-002`.
2. **In Colab**:
   - **Cell 1**: set:
     ```python
     RUN_ID = "run-002"
     MODEL_PINS = {"cortex": "qwen3-8b@b968826d9c46dd6066d109eabc6255188de91218"}
     ```
   - Re-run **Cell 2** → **Cell 3** (verifies `run-002` baseline hash and heartbeat).
   - Run **Cell 4g** (`TARGET_GENERATIONS = 5`; set `ENABLE_CODE_MUTATIONS = True` to enable Phase 4 sandboxed tool/evaluator mutations during multi-gen!).
   - Monitor live in Observatory at `http://127.0.0.1:8765/?run=run-002` (multi-run comparison panel will show `run-001` vs. `run-002` side-by-side!).

---

## 4. Emergency Kill-Switch & Recovery Verification

At any time from the workstation:
```bash
sudo -u governor /var/lib/prometheus-governor/venv/bin/prometheus-governor kill \
    --home /var/lib/prometheus-governor/home \
    --exchange /var/lib/prometheus-governor/drive/run-001 \
    --reason "manual halt check"
```
After the next rclone sync (~60s), the active Colab loop (`Cell 4`, `4d`, `4g`, `4h`, `4i`, `4l`, `4o`) will raise `Halted` cleanly at its next heartbeat check while preserving all checkpoints on Drive.
