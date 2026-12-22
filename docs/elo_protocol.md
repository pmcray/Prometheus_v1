# Frozen Hegemon Elo & Evaluation Protocol (G0)

**Protocol Version:** `g0-elo-protocol-v1`  
**Effective:** December 2026  
**Applies to:** All Prometheus v1 Hegemon Elo, gauntlet, and transformer-comparison claims from G0 onward.

---

## 1. Scoring Integrity (I-1 Invariant)

- `hegemon.RawEnv.winners()` MUST return `list[int]` (fixed in Hegemon Rust binding `crates/py/src/lib.rs`, `Option<Vec<u32>>`), never Python `bytes`.
- Every early decisive game (conquest, spaceship, domination) MUST be scored `1.0` / `0.0` for the sole winner/loser, never `0.5` draw.
- Every evaluation MUST run with **frozen memory (`learn=False`)** during test episodes (I-12). Any memory warmup MUST use a strictly disjoint seed range recorded in the report.

## 2. Frozen Anchor Pool

Every formal Elo run includes the following anchor agents:

| Anchor | Kind | Role |
| --- | --- | --- |
| `expander` | Scripted Rust strategist | Early-expansion floor |
| `sea_conqueror` | Scripted Rust strategist | Naval / amphibious mid-tier |
| `builder` | Scripted Rust strategist | Economic / wonder mid-high tier |
| `conqueror` | Scripted Rust strategist | Aggressive military high tier |
| `ppo:checkpoints/micro_entity_final.zip:view=entities` (Micro) / `ppo:checkpoints/classic_entity_transfer.zip:view=entities` (Classic) | Real Entity-Attention Transformer PPO | Neural attention baseline |
| `mcts:sims=64` | Hegemon Rust MCTS (64 sims) | Pure search baseline (optional in quick smoke, required in formal gate) |
| `llm:<model>` (`hegemon.llm.LLMAgent`) | Local open-weight vLLM Transformer (Qwen3-8B / 27B–32B) | Full-briefing interactive LLM baseline (required for G1+ GPU runs) |

## 3. Rulesets, Bug-Fix Forms & Game Lengths

| Ladder | Ruleset | Bug-Fix Flag | Turn Cap | Purpose |
| --- | --- | --- | ---: | --- |
| **Micro** | `rules/micro` | `--fixed` (or default Micro) | `150` | Fast tactical + strategic Elo (Gate G2: >= 1850, CI_lo >= 1800; Gate G3: >= 2000, CI_lo >= 1950) |
| **Classic Opening** | `rules/classic` | `--fixed` | `120` | Fast diagnostic only — MUST be labelled "120-turn opening", never full-game Elo |
| **Classic Full** | `rules/classic` | `--fixed` | `650` | Full-length strategic Elo (Gate G3: >= 2000, CI_lo >= 1950) |
| **Unknown-Variant Adaptation** | Phase-8 shifted variants (`earth_park`, `climate_breakdown`, `circumnavigation`, `new_units`, `tech_tree`, `singularity`, `nuclear_armageddon`) | `--fixed` | `150` | Zero-shot / online out-of-distribution adaptation vs pre-trained Entity-Attention PPO & LLM |

## 4. Seed Protocol & Statistical Rigor (I-10, I-13)

- **Seed range convention:** `lo..hi` is half-open (`range(lo, hi)` — e.g. `100000..100005` is 5 seeds `100000..100004`). Reports MUST state exact seed count `N` and `2*N` games per pairing (both seatings played to cancel first-mover bias).
- **Minimum sample sizes:**
  - Quick diagnostic / smoke: `>= 10` games/pairing (`5` seeds × 2 seatings) — MUST be tagged `diagnostic_only`, never used for gate pass claims.
  - Formal Gate (G2/G3): `>= 200` games/pairing (`100` paired seeds × 2 seatings).
- **Confidence intervals:** Every Elo rating and composite score MUST report a **95% percentile bootstrap confidence interval** (`>= 400` game resamples for Elo; `>= 1000` paired resamples for score deltas) via `prometheus.core.stats`.
- **Sequential promotion claims ("better than"):** Must pass Wald SPRT (`p0=0.50`, `p1=0.60`, `alpha=0.05`, `beta=0.05`) or paired bootstrap 95% CI excluding `0.0`.

## 5. Single Versioned Composite Score (I-11)

All non-Elo composite score reporting (gauntlet, adaptation curves, self-improvement audits) MUST use `prometheus.hegemon_adapter.metrics.hegemon_composite_score` (`version = "hegemon_composite_v1"`), identical to `hegemon.audit._normalised_game_score`:

- `win_part = 1.0` if `won` (or scenario `objective_met`), else `0.65` if `leading`, else `0.25` if `alive`, else `0.0`
- `margin_part = 0.5 + 0.5 * (score - opp_max_score) / (|score - opp_max_score| + 200.0)`
- `composite = 0.5 * win_part + 0.5 * margin_part`

## 6. Provenance & Reproducibility Stamping (I-15)

Every committed JSON result MUST stamp:
- `protocol_version`: `"g0-elo-protocol-v1"`
- `hegemon_commit`: exact git SHA of the Hegemon checkout/wheel
- `prometheus_commit`: exact git SHA of Prometheus v1
- `ruleset_hash`: SHA-256 hash reported by Hegemon's engine for each ruleset
- `compute_accounting`: wall-clock seconds, episode count, forward passes / tokens (for neural / LLM arms)
