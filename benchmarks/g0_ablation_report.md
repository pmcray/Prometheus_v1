# G0 Principle Ablation Report (95% Bootstrap CIs & Paired Tests)

- **Commits:** Prometheus `49299b2`, Hegemon `ae2c94d`
- **Evaluation Protocol:** Frozen memory (`learn=False`) on held-out seeds; paired 1,000-resample bootstrap CIs.

## 1. Hidden-Law Lab (Tier-1, 20 Held-Out Worlds, Budget=20)

| Arm | Mean Acc | 95% CI | Mean Budget | Delta vs Full | Delta 95% CI | p-value | Sig? |
| --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| `full` | 93.8% | [89.4%, 98.1%] | 19.6 | baseline | - | - | - |
| `no_epistemic` | 90.6% | [85.6%, 95.6%] | 20.0 | -0.0312 | [-0.0688, +0.0000] | 0.2318 | False |
| `no_memory` | 96.2% | [93.1%, 99.4%] | 20.0 | +0.0250 | [+0.0063, +0.0500] | 0.1329 | True |
| `no_transfer` | 95.6% | [91.9%, 98.8%] | 19.6 | +0.0187 | [+0.0000, +0.0500] | 0.5355 | False |

## 2. Scaled Hidden-Law (Tier-3, 14 Laws, FactoredBayesianBackend, 12 Held-Out Worlds, Budget=60)

| Arm | Mean Acc | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `full` | 96.4% | [91.7%, 100.0%] | baseline | - | - | - |
| `no_epistemic` | 94.6% | [89.9%, 98.8%] | -0.0179 | [-0.0714, +0.0238] | 0.6813 | False |
| `no_memory` | 96.4% | [91.1%, 100.0%] | +0.0000 | [-0.0179, +0.0179] | 1.0000 | False |

## 3. Hegemon Multi-Variant Suite (8 Episodes, Micro + 6 Phase-8 Variants, 45t, `learn=False`)

| Arm | Mean Composite | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? | Wall (s) |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| `full` | 0.5264 | [0.4492, 0.5784] | baseline | - | - | - | 13.9 |
| `no_hand_rules` | 0.5274 | [0.4741, 0.5800] | +0.0011 | [-0.0755, +0.0779] | 0.5415 | False | 53.6 |
| `no_epistemic` | 0.5262 | [0.4492, 0.5782] | -0.0001 | [-0.0004, +0.0000] | 1.0000 | False | 13.1 |
| `no_vsm` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 12.9 |
| `no_memory` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 12.6 |
| `no_transfer` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 12.4 |
| `no_mcts` | 0.5264 | [0.4492, 0.5784] | +0.0000 | [+0.0000, +0.0000] | 1.0000 | False | 12.4 |

## 4. Ashby Ultrastability — Mid-Run Law-Shift Recovery (12 Held-Out Worlds, Budget=120)

| Arm | Post-Shift Acc | 95% CI | Delta vs Full | Delta 95% CI | p-value | Sig? |
| --- | ---: | --- | ---: | --- | ---: | --- |
| `full_ashby_forgetting_adapt` | 94.8% | [87.5%, 100.0%] | baseline | - | - | - |
| `no_ashby_static_gen0` | 61.5% | [47.9%, 74.0%] | -0.3333 | [-0.4896, -0.1771] | 0.0080 | True |

## 5. ARC-AGI-1 Sealed `dev_val` Memory & Wake-Sleep Macros (299 `dev_train` → 100 `dev_val`, `learn=False`)

- **Sleep Compression:** `12` macros learned, `112.12` MDL bits saved (`eval_wall=72.4s`).

| Arm | pass@1 | pass@1 95% CI | pass@2 | pass@2 95% CI | Mean Cands | Delta pass@2 vs Full | p-value | Sig? |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| `full_wake_sleep_macros` | 29.0% | [20.0%, 38.0%] | 29.0% | [21.0%, 38.0%] | 240.7 | baseline | - | - |
| `no_memory_cold` | 29.0% | [21.0%, 38.0%] | 29.0% | [20.0%, 38.0%] | 246.0 | +0.0000 | 1.0000 | False |
